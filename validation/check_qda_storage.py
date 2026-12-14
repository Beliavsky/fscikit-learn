"""Validate optional QDA covariance and thin LAPACK factors; clean owned builds."""
from pathlib import Path
import ctypes, hashlib, json, os, shutil, stat, subprocess, sys, tempfile, time
import build_qda_storage as cfg
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', LOKY_MAX_CPU_COUNT='1')
import numpy as np
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
import sklearn, sklearn.discriminant_analysis as source
ROOT=cfg.ROOT
OUT=cfg.OUT
sha=cfg.sha

def main():
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed'
    assert all(sha(p)==h for p,h in package['inputs'].items())
    work=Path(package['workspace']).resolve(); consumer=work/'consumer'
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-qda-storage-')
    env=dict(os.environ, PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'])
    driver=ROOT/'app/reference_qda_storage_driver.f90'
    folder=consumer/'reference_qda_storage_driver';folder.mkdir(exist_ok=True)
    (folder/'main.f90').write_bytes(driver.read_bytes())
    with (consumer/'fpm.toml').open('a') as f:
        if 'name="reference_qda_storage_driver"' not in (consumer/'fpm.toml').read_text(): f.write('\n[[executable]]\nname="reference_qda_storage_driver"\nsource-dir="reference_qda_storage_driver"\nmain="main.f90"\n')
    with (OUT/'memory_build.log').open('w') as log:
        subprocess.run([str(cfg.FPM),'build','--compiler','gfortran.exe','--c-compiler','gcc.exe',
          '--c-flag','-std=c99 -Wall -Wextra -Werror','--flag',cfg.FLAGS,'--link-flag',
          '-static-libgfortran '+(work/'windows_locale_copy.o').as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug','--jobs','4'],
          cwd=consumer,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    binaries={p.stem:p for p in (consumer/'build').rglob('*.exe') if p.stem in cfg.TESTS+cfg.DRIVERS+['reference_qda_storage_driver']}
    assert len(binaries)==len(cfg.TESTS)+len(cfg.DRIVERS)+1
    for name in cfg.TESTS:
        with (OUT/(name+'_final.log')).open('w') as log:
            subprocess.run([str(binaries[name])],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    # GetProcessMemoryInfo keeps the native peak even when a short fit ends between polls.
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
    getmem=ctypes.windll.psapi.GetProcessMemoryInfo
    getmem.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong]
    memories=[]
    for p in [128,32768]:
        proc=subprocess.Popen([str(binaries['reference_qda_storage_driver']),str(p)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
        peak=0
        while proc.poll() is None:
            c=Counters();c.cb=ctypes.sizeof(c)
            if getmem(int(proc._handle),ctypes.byref(c),c.cb):peak=max(peak,c.PeakWorkingSetSize)
            time.sleep(.005)
        stdout,stderr=proc.communicate();assert proc.returncode==0,(stdout,stderr)
        lines=stdout.splitlines();assert list(map(int,lines[0].split()))==[p,4]
        i=np.arange(1,9)[:,None];j=np.arange(1,p+1)[None,:]
        x=np.sin(.13*j)*(.1*i)+np.cos(.07*j)*(.01*i*i)+np.sin(.21*j)*(.001*i*i*i)
        model=QuadraticDiscriminantAnalysis(reg_param=.2).fit(x,[1,1,1,1,2,2,2,2])
        expected=model._decision_function(x).ravel(order='F')
        actual=np.fromstring(lines[1],sep=' ')
        np.testing.assert_allclose(actual,expected,rtol=2.e-7,atol=2.e-7)
        np.testing.assert_allclose(np.fromstring(lines[2],sep=' '),np.concatenate(model.scalings_),rtol=2.e-10,atol=2.e-10)
        assert 0<peak<256*1024**2,(p,peak)
        memories.append(dict(features=p,class_directions=4,peak_working_set_bytes=peak,max_score_error=float(max(abs(actual-expected))),avoided_covariance_and_precision_bytes=4*p*p*8))
    for label,opts in [('full_rank',['--full-rank']),('all_cases',['--record-differences'])]:
        with (OUT/(label+'.log')).open('w') as log:
            subprocess.run([sys.executable,str(ROOT/'validation/compare_qda_svd.py'),'--executable',str(binaries['reference_qda_svd_driver']),'--report',str(OUT/(label+'.json')),*opts],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert all(sha(p)==h for p,h in package['inputs'].items())
    report=dict(status='passed',native_suites=package['tests'],memory=memories,
       sklearn=sklearn.__version__,numpy=np.__version__,source_sha256=sha(source.__file__),
       inputs={str(p):sha(p) for p in [Path(__file__),driver,ROOT/'validation/compare_qda_svd.py']},
       binaries={name:sha(p) for name,p in binaries.items()},
       comparisons={name:json.loads((OUT/(name+'.json')).read_text()) for name in ['full_rank','all_cases']})
    # Preserve counts, case identities and differences, without duplicating reports.
    for name,data in report['comparisons'].items():
        report['comparisons'][name]={k:v for k,v in data.items() if k not in ['inventory','differences']}
        report['comparisons'][name]['report_sha256']=sha(OUT/(name+'.json'))
    # Resolve and reject reparse points before recursively deleting this owned workspace.
    total=0;count=0
    for base,dirs,files in os.walk(work):
        for name in dirs+files:
            p=Path(base)/name;s=p.lstat()
            assert not (s.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT),p
            if p.is_file():total+=s.st_size;count+=1
    shutil.rmtree(work)
    report['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
