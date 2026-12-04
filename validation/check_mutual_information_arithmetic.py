"""Exact NumPy int64 oracle for MI's private modular count arithmetic."""
from pathlib import Path
import argparse,hashlib,json,os,random,subprocess
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];w=a.report.resolve().with_suffix('');w.mkdir(exist_ok=True)
    deps=a.deps.resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    source=root/'src/sklearn_mutual_information_score.f90';original=source.read_text();digest=sha(source)
    access=' public::wrap_add,wrap_product\n';adapted=original.replace('contains\n',access+'contains\n',1)
    assert adapted.replace(access,'',1)==original
    module=w/'arithmetic_module.f90';module.write_text(adapted)
    driver=w/'arithmetic_driver.f90';driver.write_text('''program arithmetic
 use sklearn_mutual_information_score,only:wrap_add,wrap_product
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 integer(int64)::a,b
 integer::u,v,i,n
 character(2048)::input,output
 call get_command_argument(1,input);call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');open(newunit=v,file=trim(output),status='replace')
 read(u,*)n
 do i=1,n
  read(u,*)a,b
  write(v,'(i0,1x,i0)')wrap_add(a,b),wrap_product(a,b)
 end do
 close(u);close(v)
end program
''')
    rng=random.Random(831);edge=[0,1,-1,65535,65536,-65536,2**31,2**32,-2**32,2**53+1,2**62,2**63-1,-2**63]
    cases=[(x,y) for x in edge for y in edge]
    cases.extend((rng.randrange(-2**63,2**63),rng.randrange(-2**63,2**63)) for _ in range(10000))
    inp=w/'input.txt';out=w/'output.txt';inp.write_text(str(len(cases))+'\n'+'\n'.join(f'{x} {y}' for x,y in cases)+'\n')
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    flags=['-O3','-funroll-loops'] if a.profile=='optimized' else ['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    obj=w/'arithmetic.o';exe=w/'arithmetic.exe'
    subprocess.run([str(fc),'-ffree-line-length-none',*flags,'-I'+str(deps),'-J'+str(w),'-c',str(module),'-o',str(obj)],stdin=subprocess.DEVNULL,check=True)
    subprocess.run([str(fc),'-ffree-line-length-none',*flags,'-I'+str(w),'-I'+str(deps),str(driver),str(obj),str(deps/'dependency.a'),
                    '-static-libgfortran',str(deps/'windows_locale_copy.o'),'-Wl,--wrap=setlocale','-o',str(exe)],stdin=subprocess.DEVNULL,check=True)
    subprocess.run([str(exe),str(inp),str(out)],stdin=subprocess.DEVNULL,check=True)
    lines=out.read_text().splitlines();assert len(lines)==len(cases);failures=[]
    for index,(line,(x,y)) in enumerate(zip(lines,cases)):
        actual=list(map(int,line.split()));expected=[int(np.add(np.int64(x),np.int64(y))),int(np.multiply(np.int64(x),np.int64(y)))]
        if actual!=expected:failures.append(dict(index=index,inputs=[x,y],actual=actual,expected=expected))
    assert sha(source)==digest
    a.report.write_text(json.dumps(dict(passed=not failures,cases=len(cases),failures=failures,profile=a.profile,
        source_sha256=digest,adaptation='Only public access to two private helpers added; calculation text unchanged.',
        executable_sha256=sha(exe),driver_sha256=sha(driver),adapted_module_sha256=sha(module),
        input_sha256=sha(inp),output_sha256=sha(out)),indent=2)+'\n')
    print('MI private modular arithmetic:',len(cases),'exact NumPy comparisons;',len(failures),'failures',flush=True)
    raise SystemExit(bool(failures))


if __name__=='__main__':main()
