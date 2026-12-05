"""Typed CSC scaling against sklearn, including SciPy transpose pruning."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csc_matrix,csc_array
from sklearn.utils.sparsefuncs import inplace_column_scale,inplace_row_scale


def fixtures():
    shapes=[(0,0),(0,3),(3,0),(1,1),(3,5),(8,4)]
    for number,((n,p),axis,dtype,capacity) in enumerate(itertools.product(shapes,range(2),range(9),range(3))):
        yield dict(n=n,p=p,axis=axis,dtype=dtype,capacity=capacity,array=bool(number%2))
    for (n,p),axis in itertools.product([(3,5),(0,3),(3,0),(0,0)],range(2)):
        expected=p if axis==0 else n
        for count in [expected+1,max(0,expected-1)]:
            if count!=expected:yield dict(n=n,p=p,axis=axis,dtype=0,capacity=0,array=False,count=count)


def matrix(c):
    n,p=c['n'],c['p'];rng=np.random.RandomState(124+n*17+p*31+c['dtype'])
    ptr=[0];indices=[];data=[]
    for j in range(p):
        count=int(rng.randint(2*n+1)) if n else 0
        indices.extend(rng.randint(n,size=count).tolist() if n else [])
        data.extend(rng.choice([-0.,0.,1.,-3.,np.nan,np.inf,-np.inf,1.e308,-1.e308,np.nextafter(0.,1.)],count).tolist())
        ptr.append(len(data))
    active=len(data);capacity=active
    if c['capacity'] and n and p:capacity=2*active+c['capacity']
    indices.extend(np.resize(np.arange(n),capacity-active).tolist() if n else [])
    data.extend(np.resize([np.nan,-0.,1.e308,-3.],capacity-active).tolist())
    cls=csc_array if c['array'] else csc_matrix
    x=cls((np.asarray(data[:active]),np.asarray(indices[:active],dtype=int),np.asarray(ptr)),shape=(n,p))
    x.indices=np.asarray(indices,dtype=x.indices.dtype);x.data=np.asarray(data,dtype=float).copy()
    assert x.data.base is None
    return x


def scale(c):
    count=c.get('count',c['p'] if c['axis']==0 else c['n']);dtype=c['dtype']
    if dtype==0:return np.resize(np.array([-0.,0.,1.,-3.,np.nan,np.inf,1.e308]),count)
    if dtype==1:return np.resize(np.array([-0.,0.,1.,-3.,np.nan,np.inf,1.e30],dtype=np.float32),count)
    if dtype==2:return np.resize(np.array([-2147483648,2147483647,0,1,-3],dtype=np.int32),count)
    if dtype==3:return np.resize(np.array([-9223372036854775808,9223372036854775807,9007199254740993,0,1,-3],dtype=np.int64),count)
    if dtype==4:return np.resize(np.array([-128,127,0,1,-3],dtype=np.int8),count)
    if dtype==5:return np.resize(np.array([-32768,32767,0,1,-3],dtype=np.int16),count)
    if dtype==6:return np.resize(np.array([False,True],dtype=bool),count)
    if dtype==7:return np.full(count,1+2j,dtype=np.complex128)
    return np.full(count,'1',dtype='U1')


def run(executable,report):
    import sklearn,scipy,sklearn.utils.sparsefuncs as source
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__).resolve(),Path(source.__file__)]};records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-scaling-inputs-') as directory:
        inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
        for number,c in enumerate(fixtures()):
            x=matrix(c);s=scale(c);ptr=x.indptr.copy();indices=x.indices.copy()
            shared=bool(np.shares_memory(x.data,x.T.data))
            rows=[f'{c["n"]} {c["p"]} {len(x.data)} {c["axis"]} {c["dtype"]} {len(s)}',' '.join(map(str,ptr+1))]
            if len(x.data):rows+=[' '.join(map(str,indices+1)),' '.join(format(v,'.17g') for v in x.data)]
            if len(s):
                if c['dtype']==7:rows+=[' '.join(f'({v.real},{v.imag})' for v in s)]
                elif c['dtype']!=8:rows+=[' '.join(str(int(v)) if 2<=c['dtype']<=6 else format(v,'.17g') for v in s)]
            inp.write_text('\n'.join(rows)+'\n');error=None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:(inplace_column_scale if c['axis']==0 else inplace_row_scale)(x,s)
                except (ValueError,TypeError,AssertionError) as problem:error=type(problem).__name__+': '+str(problem)
            assert np.array_equal(x.indptr,ptr) and np.array_equal(x.indices,indices)
            native=subprocess.run([str(executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];actual=None
            if bool(native.returncode)!=bool(error):differences.append('rejection')
            if error is None and native.returncode==0:
                rows=out.read_text().splitlines();metadata=list(map(int,rows[0].split()))
                n_ptr=np.fromstring(rows[1],sep=' ',dtype=int);n_idx=np.fromstring(rows[2],sep=' ',dtype=int)
                actual=np.fromstring(rows[3],sep=' ')
                if metadata!=[len(x.data),int(x.nnz)]:differences.append('metadata')
                if not np.array_equal(n_ptr,ptr+1) or not np.array_equal(n_idx,indices+1):differences.append('structure')
                if not np.array_equal(actual,x.data,equal_nan=True):differences.append('data')
                if actual.shape==x.data.shape:
                    zero=x.data==0
                    if not np.array_equal(np.signbit(actual[zero]),np.signbit(x.data[zero])):differences.append('signed zeros')
            records.append(dict(case=number,config=c,active=int(x.nnz),capacity=len(x.data),source_transpose_shares=shared,
                expected=x.data.tolist(),actual=None if actual is None else actual.tolist(),source_error=error,
                source_warnings=[str(t.message) for t in caught],differences=differences,stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']]
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records),failures=failures,
        paired_rejections=sum(bool(t['source_error']) and not t['differences'] for t in records),
        records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__)),indent=2)+'\n')
    print('CSC typed scaling:',len(records),'cases; strict differences:',failures,flush=True)
    return not failures


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();raise SystemExit(not run(a.executable.resolve(),a.report))
