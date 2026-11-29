"""Compare every bundled value, label, image and metadata byte with sklearn."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import sklearn
from sklearn import datasets
from compare_calibrated_boosting import parse

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
NAMES=['iris','wine','breast_cancer','diabetes','linnerud','digits']

def codes(values):
    values=list(map(str,values));width=max(map(len,values))
    return np.array([[ord(c) for c in value.ljust(width)] for value in values])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--invalid-executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True)
    args=ap.parse_args();exe=args.executable.resolve();digest=sha(exe)
    manifest=json.loads((ROOT/'data/sklearn_toy/provenance.json').read_text())
    assert sklearn.__version__==manifest['sklearn']=='1.6.1'
    source=Path(inspect.getfile(datasets)).parent
    for name,digest_source in manifest['source_sha256'].items():
        assert sha(source/name)==digest_source,name
        if name.startswith(('data/','descr/')):assert sha(ROOT/'data/sklearn_toy'/Path(name).name)==digest_source,name
    assert sha(ROOT/'src/sklearn_toy_data.f90')==manifest['generated_sha256']
    checks=[];configs=[];max_error=0.;elements=0;rejections=[]
    with tempfile.TemporaryDirectory(prefix='toy-loader-cwd-') as cwd:
        for which,name in enumerate(NAMES,1):
            options=[0,1,2] if name=='diabetes' else list(range(11)) if name=='digits' else [0]
            for option in options:
                kwargs={}
                if name=='diabetes' and option!=2:kwargs['scaled']=bool(option)
                if name=='digits' and option:kwargs['n_class']=option
                b=getattr(datasets,'load_'+name)(**kwargs)
                wanted=dict(data=b.data,target=b.target[:,None] if b.target.ndim==1 else b.target,
                            features=codes(b.feature_names),description=np.array([[ord(c) for c in b.DESCR]]))
                if name=='digits':wanted.update(images=b.images.reshape(len(b.target),64),target_values=b.target_names[None])
                elif 'target_names' in b:wanted['targets']=codes(b.target_names)
                run=subprocess.run([str(exe),str(which),str(option)],cwd=cwd,capture_output=True,text=True)
                assert run.returncode==0,(name,option,run.stderr[-3000:])
                actual=parse(run.stdout);assert actual.keys()==wanted.keys(),(name,option,actual.keys(),wanted.keys())
                for field,expected in wanted.items():
                    got=actual[field]
                    if name=='diabetes' and option!=0 and field=='data':
                        np.testing.assert_allclose(got,expected,atol=2e-14,rtol=2e-14)
                        max_error=max(max_error,float(np.max(abs(got-expected))))
                    else:np.testing.assert_array_equal(got,expected,err_msg=str((name,option,field)))
                    elements+=expected.size
                    checks.append(dict(dataset=name,option=option,field=field,elements=int(expected.size),passed=True))
                configs.append(dict(dataset=name,option=option))
        for classes in [0,11]:
            try:datasets.load_digits(n_class=classes)
            except ValueError as error:source_error=type(error).__name__
            else:raise AssertionError('source accepted invalid n_class')
            run=subprocess.run([str(args.invalid_executable.resolve()),str(classes)],cwd=cwd,capture_output=True,text=True)
            output=run.stdout+run.stderr
            assert run.returncode!=0 and 'digits n_class must lie between one and ten' in output,output
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,output
            rejections.append(dict(n_class=classes,source_error=source_error,passed=True))
    assert sha(exe)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,fixtures=len(configs),
        comparison_groups=len(checks),elements=elements,checks=checks,configurations=configs,rejections=rejections,
        max_scaled_diabetes_error=max_error,all_other_fields_exact=True,unrelated_working_directory=True,
        sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__),
        source_sha256=manifest['source_sha256']),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'groups /',elements,'values and metadata bytes passed;',len(rejections),'rejections')

if __name__=='__main__':main()
