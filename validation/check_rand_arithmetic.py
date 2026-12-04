"""Exact Python-integer oracle for the private portable Rand limb arithmetic."""
from pathlib import Path
import argparse,hashlib,json,os,random,subprocess


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];w=a.report.resolve().with_suffix('');w.mkdir(exist_ok=True)
    deps=a.deps.resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    source=root/'src/sklearn_rand_scores.f90';original=source.read_text();digest=sha(source)
    access=' public::product,add,difference_real,wide_real\n'
    adapted=original.replace('contains\n',access+'contains\n',1)
    assert adapted.replace(access,'',1)==original
    module=w/'arithmetic_module.f90';module.write_text(adapted)
    driver=w/'arithmetic_driver.f90';driver.write_text('''program arithmetic
 use sklearn_rand_scores,only:product,add,difference_real,wide_real
 use sklearn_common,only:dp
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 integer(int64)::a,b,c,d
 integer::u,v,i,n
 real(dp)::x(4)
 character(2048)::input,output
 call get_command_argument(1,input);call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');open(newunit=v,file=trim(output),status='replace')
 read(u,*)n
 do i=1,n
  read(u,*)a,b,c,d
  x(1)=wide_real(product(a,b));x(2)=wide_real(add(product(a,b),product(c,d)))
  x(3)=difference_real(product(a,b),product(c,d));x(4)=0
  if(x(2)>0)x(4)=2._dp*x(3)/x(2)
  write(v,'(4es26.17e3)')x
 end do
 close(u);close(v)
end program
''')
    rng=random.Random(831);cases=[]
    edge=[0,1,2,3,2**16-1,2**16,2**32-1,2**32,2**53-1,2**53,2**53+1,2**62,2**63-1]
    for x in edge:
        for y in edge:
            cases.extend([(x,y,y,x),(x,y,0,0),(x,y,1,1),(x,y,x,max(y-1,0))])
    # Exact halfway/sticky-bit conversions and signed near-cancellation.
    for bit in range(54,127):
        high=1<<(bit//2);low=1<<(bit-bit//2)
        for delta in [-3,-2,-1,0,1,2,3]:
            if high+delta<2**63 and low<2**63:cases.append((high+delta,low,high,low))
    for i in range(10000):
        bits=rng.randrange(1,64)
        cases.append(tuple(rng.getrandbits(bits) for _ in range(4)))
    inp=w/'input.txt';out=w/'output.txt';inp.write_text(str(len(cases))+'\n'+'\n'.join(' '.join(map(str,c)) for c in cases)+'\n')
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    flags=['-O3','-funroll-loops'] if a.profile=='optimized' else ['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    obj=w/'arithmetic.o';exe=w/'arithmetic.exe'
    subprocess.run([str(fc),'-ffree-line-length-none',*flags,'-I'+str(deps),'-J'+str(w),'-c',str(module),'-o',str(obj)],stdin=subprocess.DEVNULL,check=True)
    subprocess.run([str(fc),'-ffree-line-length-none',*flags,'-I'+str(w),'-I'+str(deps),str(driver),str(obj),str(deps/'dependency.a'),
                    '-static-libgfortran',str(deps/'windows_locale_copy.o'),'-Wl,--wrap=setlocale','-o',str(exe)],stdin=subprocess.DEVNULL,check=True)
    subprocess.run([str(exe),str(inp),str(out)],stdin=subprocess.DEVNULL,check=True)
    lines=out.read_text().splitlines();assert len(lines)==len(cases)
    failures=[]
    for index,(line,(x,y,z,t)) in enumerate(zip(lines,cases)):
        actual=list(map(float,line.split()));p=x*y;q=z*t
        expected=[float(p),float(p+q),float(p-q),2.0*(p-q)/(p+q) if p+q else 0.0]
        if [v.hex() for v in actual]!=[v.hex() for v in expected]:
            failures.append(dict(index=index,inputs=[x,y,z,t],actual=actual,expected=expected))
    assert sha(source)==digest
    a.report.write_text(json.dumps(dict(passed=not failures,cases=len(cases),failures=failures,profile=a.profile,
        source_sha256=digest,adaptation='Only public access to four private helpers added; calculation text unchanged.',
        executable_sha256=sha(exe),driver_sha256=sha(driver),adapted_module_sha256=sha(module),
        input_sha256=sha(inp),output_sha256=sha(out)),indent=2)+'\n')
    print('Rand private wide arithmetic:',len(cases),'exact Python comparisons;',len(failures),'failures',flush=True)
    raise SystemExit(bool(failures))


if __name__=='__main__':main()
