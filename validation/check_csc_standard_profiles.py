"""Checked/scoped-O3 CSC StandardScaler and facade regression builds with checkpoints."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--work-dir',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];work=a.work_dir.resolve();deps=a.deps.resolve()
    work.mkdir(parents=True,exist_ok=True);a.report.parent.mkdir(parents=True,exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    tests=['test_standard_streaming', 'test_standard_integration', 'test_preprocessing_metrics', 'test_power_transform', 'test_power_edges', 'test_pipeline', 'test_pipeline_matrix', 'test_pipeline_supervised', 'test_frozen', 'test_kmeans_seeding', 'test_elkan_kmeans', 'test_minibatch_kmeans', 'test_linear', 'test_sparse_moments', 'test_csc_moments', 'test_csc_standard']
    inputs=[*[root/'src'/(n+'.f90') for n in ['sklearn_standard_scaling']],root/'app/reference_csc_standard_driver.f90',
        root/'example/csc_standard.f90',root/'LICENSE',root/'LICENSES/NetworkX-LICENSE.txt',root/'LICENSES/scikit-learn-COPYING',
        root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable),*deps.iterdir()]
    inputs+=[root/'test'/(name+'.f90') for name in tests]+list((root/'validation').glob('*.py'))
    frozen={str(p):sha(p) for p in inputs if p.is_file()}
    result=dict(profile=a.profile,status='running',inputs_sha256=frozen,objects_sha256={},binaries={},native=[],audits={})
    def save():a.report.write_text(json.dumps(result,indent=2)+'\n')
    def run(command,**kw):return subprocess.run(list(map(str,command)),stdin=subprocess.DEVNULL,**kw)
    save();objects=[]
    flags=['-ffree-line-length-none','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    for name in ['sklearn_standard_scaling']:
        obj=work/(name+'.o');mode=['-O3','-funroll-loops'] if a.profile=='optimized' and name in {'sklearn_standard_scaling'} else checked
        run([fc,*flags,*mode,'-c',root/'src'/(name+'.f90'),'-o',obj],check=True)
        objects.append(obj);result['objects_sha256'][str(obj)]=sha(obj);save()
    for folder,names in [('test',tests),('app',['reference_csc_standard_driver']),('example',['csc_standard'])]:
        for name in names:
            exe=work/(name+'.exe')
            run([fc,*flags,*checked,root/folder/(name+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o',
                '-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
            result['binaries'][name]=dict(path=str(exe),sha256=sha(exe));save()
            if folder!='app':
                p=run([exe],capture_output=True,text=True)
                result['native'].append(dict(program=name,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                print(a.profile,name,p.returncode,flush=True);assert p.returncode==0,result['native'][-1]
    reference=a.report.with_name(a.report.stem+'_reference.json')
    p=run([sys.executable,root/'validation/compare_csc_standard.py','--executable',result['binaries']['reference_csc_standard_driver']['path'],
        '--report',reference]);data=json.loads(reference.read_text())
    result['audits']['reference']=dict(path=str(reference.resolve()),sha256=sha(reference),failures=data['failures']);save()
    assert p.returncode==0 and not data['failures']
    assert frozen=={p:sha(p) for p in frozen},'CSC StandardScaler validation inputs changed'
    result['status']='complete';save()


if __name__=='__main__':main()
