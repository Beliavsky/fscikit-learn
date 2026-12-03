"""Checked/O3 CSR label diffusion, facade, native guards and retained graph references."""
import argparse,ast,hashlib,json,os,re,subprocess,tempfile,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
PROGRAMS=['test_sparse_label_diffusion','test_graph_learning','test_self_training']
DRIVERS=['reference_sparse_label_diffusion_driver','reference_graph_driver']


def dependency_scope():
    files={p.stem:p for p in (ROOT/'src').glob('sklearn*.f90')}
    deps={n:set(re.findall(r'^\s*use\s+(sklearn\w*)',p.read_text(),re.M|re.I))&files.keys() for n,p in files.items()}
    scope={'sklearn_semi_supervised'}
    while True:
        expanded=scope|{n for n,d in deps.items() if d&scope}
        if expanded==scope:break
        scope=expanded
    order=[]
    while len(order)<len(scope):
        ready=sorted(n for n in scope-set(order) if (deps[n]&scope)<=set(order));assert ready
        order.extend(ready)
    return order
MODULES=dependency_scope()


def helper_inputs(paths):
    pending=list(paths);seen=set(paths)
    while pending:
        name=pending.pop()
        if not name.endswith('.py'):continue
        for node in ast.walk(ast.parse((ROOT/name).read_text())):
            modules=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
            for module in modules:
                if not module:continue
                local=ROOT/'validation'/(module.split('.')[0]+'.py')
                if local.is_file():
                    p=str(local.relative_to(ROOT))
                    if p not in seen:seen.add(p);pending.append(p)
    return sorted(seen)


def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','archive','compiler','shim','report']:ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);args=ap.parse_args()
    for key in ['objects','archive','compiler','shim','report']:setattr(args,key,getattr(args,key).resolve())
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1');os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ['PATH']
    import sklearn,numpy,scipy
    import numpy._core._multiarray_umath as np_binary
    import sklearn.utils.sparsefuncs_fast as normalization_binary
    import scipy.sparse._sparsetools as sparse_binary
    source=Path(sklearn.__file__).parent;sp=Path(scipy.__file__).parent
    sources={str(source/p):sha(source/p) for p in ['semi_supervised/_label_propagation.py','neighbors/_base.py','metrics/pairwise.py']}
    sources.update({str(sp/p):sha(sp/p) for p in ['sparse/csgraph/_laplacian.py','sparse/_csr.py','sparse/_compressed.py']})
    for module in [np_binary,normalization_binary,sparse_binary]:sources[module.__file__]=sha(module.__file__)
    paths=[str(p.relative_to(ROOT)) for p in (ROOT/'src').glob('sklearn*.f90')]
    paths += ['test/'+n+'.f90' for n in PROGRAMS]+['app/'+n+'.f90' for n in DRIVERS]
    paths += ['example/sparse_label_diffusion.f90','validation/check_sparse_label_diffusion_profiles.py','validation/audit_sparse_label_diffusion.py','validation/check_sparse_label_diffusion_invalid.py','validation/compare_sparse_label_diffusion.py','validation/probe_sparse_label_diffusion.py','validation/compare_graph_algorithms.py','THIRD_PARTY_NOTICES.md','LICENSE','LICENSES/scikit-learn-COPYING','LICENSES/scipy-COPYING']
    inputs={p:sha(ROOT/p) for p in helper_inputs(paths)};deps={str(p):sha(p) for p in args.objects.glob('*.mod')}
    archive_digest=sha(args.archive)
    result=dict(verification_complete=False,profile=args.profile,scope=MODULES,native=[],comparisons={},inputs_sha256=inputs,source_sha256=sources,dependency_modules_sha256=deps,archive_sha256=archive_digest,compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim))
    def save():args.report.write_text(json.dumps(result,indent=2)+'\n')
    save()
    with tempfile.TemporaryDirectory(prefix='label-diffusion-',dir=args.report.parent) as folder:
        work=Path(folder);flags=['-J'+str(work),'-I'+str(work),'-I'+str(args.objects)]
        checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
        for module in MODULES:
            obj=work/(module+'.o')
            subprocess.run([str(args.compiler),*(['-O3','-funroll-loops'] if args.profile=='optimized' else checked),*flags,'-c',str(ROOT/'src'/(module+'.f90')),'-o',str(obj)],check=True);objects.append(obj)
        result['objects_sha256']={p.name:sha(p) for p in objects};save()
        def link(source,binary):
            subprocess.run([str(args.compiler),*checked,*flags,str(source),*map(str,reversed(objects)),str(args.archive),'-static-libgfortran',str(args.shim),'-Wl,--wrap=setlocale','-o',str(binary)],check=True)
        for folder,names in [('test',PROGRAMS),('app',DRIVERS),('example',['sparse_label_diffusion'])]:
            for name in names:link(ROOT/folder/(name+'.f90'),work/(name+'.exe'))
        facade=work/'facade.f90';facade.write_text((ROOT/'test/test_sparse_label_diffusion.f90').read_text().replace('use sklearn_semi_supervised,only:', 'use sklearn,only:',1));link(facade,work/'facade.exe')
        subprocess.run([str(work/'facade.exe')],check=True);result['facade_verified']=True
        for name in PROGRAMS:
            binary=work/(name+'.exe');digest=sha(binary);run=subprocess.run([str(binary)],text=True,capture_output=True)
            assert run.returncode==0,(name,run.stdout,run.stderr);assert sha(binary)==digest
            result['native'].append(dict(program=name,passed=True,binary_sha256=digest));print(name,'PASS',flush=True)
        example=work/'sparse_label_diffusion.exe';run=subprocess.run([str(example)],text=True,capture_output=True,check=True)
        assert 'RBF labels:' in run.stdout and 'Spreading labels:' in run.stdout and 'NaN' in run.stdout
        for label in ['RBF labels','Spreading labels']:
            line=next(l for l in run.stdout.splitlines() if l.strip().startswith(label+':'))
            assert list(map(int,line.split(':',1)[1].split()))==[-7,11]
        result['example_verified']=True;result['example_sha256']=sha(example);save()
        for key,script,binary in [('sparse','compare_sparse_label_diffusion.py','reference_sparse_label_diffusion_driver'),('invalid','check_sparse_label_diffusion_invalid.py','test_sparse_label_diffusion')]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json');exe=work/(binary+'.exe');digest=sha(exe)
            subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(exe),'--report',str(report)],check=True)
            assert sha(exe)==digest;result['comparisons'][key]=dict(report=str(report),sha256=sha(report),executable_sha256=digest);save()
        legacy=work/'legacy';profile='checked' if args.profile=='checked' else 'release';exe=work/'reference_graph_driver.exe';digest=sha(exe)
        subprocess.run([sys.executable,str(ROOT/'validation/compare_graph_algorithms.py'),'--executable',str(exe),'--results-dir',str(legacy),'--profile',profile],check=True)
        report=args.report.with_name(args.report.stem+'_legacy.json');shutil.copyfile(legacy/('graph_report_'+profile+'.json'),report)
        assert sha(exe)==digest;result['comparisons']['legacy']=dict(report=str(report),sha256=sha(report),executable_sha256=digest);save()
    assert sha(args.archive)==archive_digest
    assert all(sha(ROOT/p)==d for p,d in inputs.items()) and all(sha(p)==d for p,d in sources.items()) and all(sha(p)==d for p,d in deps.items())
    result['verification_complete']=True;save();print(args.profile,'CSR label diffusion integration COMPLETE',flush=True)


if __name__=='__main__':main()
