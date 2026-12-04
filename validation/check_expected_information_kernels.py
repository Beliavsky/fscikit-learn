"""One-ULP SciPy gammaln and exact C scalar audit for expected information."""
from pathlib import Path
import argparse,ctypes,ctypes.util,hashlib,json,os,random,subprocess
import numpy as np
import scipy
from scipy.special import gammaln


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();r=Path(__file__).resolve().parents[1];w=a.report.resolve().with_suffix('');w.mkdir(exist_ok=True)
    d=a.deps.resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    source=r/'src/sklearn_expected_information.f90';original=source.read_text();access=' public::scipy_log_factorial,source_lgamma,source_log,source_exp\n'
    adapted=original.replace('contains\n',access+'contains\n',1);assert adapted.replace(access,'',1)==original
    module=w/'kernel_module.f90';module.write_text(adapted)
    driver=w/'kernel_driver.f90';driver.write_text('''program kernels
 use sklearn_expected_information,only:scipy_log_factorial,source_lgamma,source_log,source_exp
 use sklearn_common,only:dp
 implicit none
 integer::n,i,k,u,v
 character(2048)::input,output
 call get_command_argument(1,input);call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');open(newunit=v,file=trim(output),status='replace');read(u,*)n
 do i=1,n
  read(u,*)k
  write(v,'(4es26.17e3)')scipy_log_factorial(k),source_lgamma(real(k,dp)+1), &
   source_log(real(k,dp)+1),source_exp(-real(k,dp)/7._dp)
 end do
 close(u);close(v)
end program
''')
    rng=random.Random(42);values=list(range(4097))+[99999998,99999999,100000000,100000001,2**31-2,2**31-1]
    values+= [rng.randrange(2**31) for _ in range(5000)]
    inp=w/'input.txt';out=w/'output.txt';inp.write_text(str(len(values))+'\n'+'\n'.join(map(str,values))+'\n')
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    flags=['-O3','-funroll-loops'] if a.profile=='optimized' else ['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    cobj=w/'runtime.o';obj=w/'kernel.o';exe=w/'kernels.exe'
    subprocess.run([str(fc.parent/'gcc.exe'),'-std=c99','-Wall','-Wextra','-Werror','-O2','-c',str(r/'src/sklearn_expected_information_math.c'),'-o',str(cobj)],stdin=subprocess.DEVNULL,check=True)
    subprocess.run([str(fc),'-ffree-line-length-none',*flags,'-I'+str(d),'-J'+str(w),'-c',str(module),'-o',str(obj)],stdin=subprocess.DEVNULL,check=True)
    subprocess.run([str(fc),'-ffree-line-length-none',*flags,'-I'+str(w),'-I'+str(d),str(driver),str(obj),str(cobj),str(d/'dependency.a'),
        '-static-libgfortran',str(d/'windows_locale_copy.o'),'-Wl,--wrap=setlocale','-o',str(exe)],stdin=subprocess.DEVNULL,check=True)
    subprocess.run([str(exe),str(inp),str(out)],stdin=subprocess.DEVNULL,check=True)
    runtime=ctypes.CDLL('ucrtbase.dll' if os.name=='nt' else ctypes.util.find_library('m'))
    functions=[getattr(runtime,name) for name in ['lgamma','log','exp']]
    for f in functions:f.argtypes=[ctypes.c_double];f.restype=ctypes.c_double
    actual=np.loadtxt(out);expected=np.array([[float(gammaln(float(n)+1)),functions[0](float(n)+1),
        functions[1](float(n)+1),functions[2](-float(n)/7)] for n in values])
    differences=np.argwhere(actual.view(np.uint64)!=expected.view(np.uint64))
    distance=np.maximum(actual[:,0].view(np.uint64),expected[:,0].view(np.uint64))-np.minimum(actual[:,0].view(np.uint64),expected[:,0].view(np.uint64))
    records=[dict(case=int(i),n=values[i],kernel=['gammaln','lgamma','log','exp'][j],native=actual[i,j].hex(),source=expected[i,j].hex()) for i,j in differences]
    failures=[item for item,(i,j) in zip(records,differences) if j!=0 or distance[i]>1]
    a.report.write_text(json.dumps(dict(passed=not len(failures),cases=len(values),comparisons=4*len(values),failures=failures,
        differences=records,gammaln_max_ulp=int(distance.max()),
        profile=a.profile,scipy=scipy.__version__,source_sha256=sha(source),c_source_sha256=sha(r/'src/sklearn_expected_information_math.c'),
        inputs_sha256={str(p):sha(p) for p in [module,driver,inp,out,exe,cobj,obj]},
        reference_sha256={str(p):sha(p) for p in Path(scipy.__file__).parent.glob('special/_special_ufuncs*.pyd')}),indent=2)+'\n')
    print('Expected-information kernels:',len(values),'cases,',4*len(values),'comparisons;',len(differences),'one-ULP gamma differences;',len(failures),'failures',flush=True)
    raise SystemExit(bool(len(failures)))


if __name__=='__main__':main()
