"""Source CSR/CSC permutations: exact raw storage and logical dense prefixes."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.utils.sparsefuncs import inplace_swap_row,inplace_swap_column,inplace_swap_row_csr,inplace_swap_row_csc


def fixtures():
    shapes=[(0,0),(0,4),(4,0),(1,1),(2,5),(5,2),(7,7),(31,17)]
    for (n,p),fmt,variant in itertools.product(shapes,range(2),range(3)):
        rng=np.random.RandomState(751+n*31+p*17+variant)
        outer,inner=(n,p) if fmt==0 else (p,n)
        ptr=[0];indices=[];data=[]
        choices=[0.,-0.,1.,-3.,1.e100,-1.e100]
        if variant==2:choices+=[np.nan,np.inf,-np.inf]
        for i in range(outer):
            count=rng.randint(0,2*inner+1) if inner else 0
            indices.extend(rng.randint(inner,size=count).tolist() if inner else [])
            data.extend(rng.choice(choices,count).tolist());ptr.append(len(data))
        matrix=(csr_matrix if fmt==0 else csc_matrix)((data,indices,ptr),shape=(n,p))
        operations=[]
        if n:
            operations += [(1,0,n-1),(1,-1,-n),(1,n//2,n//2),(3 if fmt==0 else 4,0,n-1)]
        if p:operations += [(2,0,p-1),(2,-1,-p),(2,p//2,p//2)]
        operations += [(5,0,0),(5,0,0)]
        yield matrix,operations,dict(shape=[n,p],format=fmt,variant=variant)
    for seed,fmt in itertools.product(range(16),range(2)):
        n,p=[(2,7),(7,2),(17,31)][seed%3];rng=np.random.RandomState(1401+seed)
        outer,inner=(n,p) if fmt==0 else (p,n)
        ptr=[0];indices=[];data=[]
        for i in range(outer):
            count=rng.randint(2*inner+1);indices.extend(rng.randint(inner,size=count).tolist())
            data.extend(rng.choice([0.,-0.,1.,-3.,np.nan,np.inf,-np.inf],count).tolist());ptr.append(len(data))
        matrix=(csr_matrix if fmt==0 else csc_matrix)((data,indices,ptr),shape=(n,p))
        operations=[];current=fmt
        for step in range(20):
            op=int(rng.choice([1,2,3,5]))
            if op==5:operations.append((op,0,0));current=1-current;continue
            if op==3:op=3 if current==0 else 4
            extent=p if op==2 else n;m=int(rng.randint(extent));k=int(rng.randint(extent))
            if rng.randint(2):m-=extent
            if rng.randint(2):k-=extent
            operations.append((op,m,k))
        yield matrix,operations,dict(shape=[n,p],format=fmt,seed=seed,kind='random sequence')


def snapshot(x):
    return dict(format=int(x.format=='csc'),shape=list(x.shape),slots=len(x.data),nnz=int(x.nnz),
        indptr=x.indptr.copy()+1,indices=x.indices.copy()+1,data=x.data.copy(),dense=x.toarray())


def run(executable,report):
    import sklearn,scipy,sklearn.utils.sparsefuncs as source
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__).resolve(),Path(source.__file__)]};records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-sparse-permutation-inputs-') as directory:
        inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
        for number,(matrix,operations,config) in enumerate(fixtures()):
            original=snapshot(matrix);n,p=matrix.shape
            lines=[f'{original["format"]} {n} {p} {len(matrix.data)} {len(operations)}',' '.join(map(str,matrix.indptr+1))]
            if len(matrix.data):lines+=[' '.join(map(str,matrix.indices+1)),' '.join(format(v,'.17g') for v in matrix.data)]
            lines+=[' '.join(map(str,[op,m+1 if m>=0 else m,k+1 if k>=0 else k])) for op,m,k in operations]
            inp.write_text('\n'.join(lines)+'\n');expected=[original]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                for op,m,k in operations:
                    if op==1:inplace_swap_row(matrix,m,k)
                    elif op==2:inplace_swap_column(matrix,m,k)
                    elif op==3:inplace_swap_row_csr(matrix,m,k)
                    elif op==4:inplace_swap_row_csc(matrix,m,k)
                    else:matrix=matrix.tocsc() if matrix.format=='csr' else matrix.tocsr()
                    expected.append(snapshot(matrix))
            native=subprocess.run([str(executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];actual=[]
            if native.returncode:differences.append('native execution')
            else:
                rows=out.read_text().splitlines()
                if len(rows)!=5*len(expected):differences.append('snapshot count')
                else:
                    for stage,wanted in enumerate(expected):
                        fmt,an,ap,slots,nnz=map(int,rows[5*stage].split())
                        values=dict(indptr=np.fromstring(rows[5*stage+1],sep=' ',dtype=int),indices=np.fromstring(rows[5*stage+2],sep=' ',dtype=int),
                            data=np.fromstring(rows[5*stage+3],sep=' '),dense=np.fromstring(rows[5*stage+4],sep=' ').reshape((an,ap),order='F'))
                        if [fmt,an,ap,slots,nnz]!=[wanted['format'],n,p,wanted['slots'],wanted['nnz']]:differences.append(f'{stage}:metadata')
                        for key,value in values.items():
                            if not np.array_equal(value,wanted[key],equal_nan=True):differences.append(f'{stage}:{key}')
                            elif key=='data' and not np.array_equal(np.signbit(value[value==0]),np.signbit(wanted[key][wanted[key]==0])):
                                differences.append(f'{stage}:signed zeros')
                        actual.append(dict(metadata=[fmt,an,ap,slots,nnz],**{k:v.tolist() for k,v in values.items()}))
            records.append(dict(case=number,config=config,operations=operations,differences=differences,
                expected=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in t.items()} for t in expected],actual=actual,
                source_warnings=[str(t.message) for t in caught],stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']]
    result=dict(configurations=len(records),snapshots=sum(len(t['expected']) for t in records),failures=failures,
        records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
    report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(result,indent=2)+'\n')
    print('Sparse CSR/CSC permutations:',len(records),'cases;',result['snapshots'],'snapshots; strict differences:',failures,flush=True)
    return not failures


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();raise SystemExit(not run(a.executable.resolve(),a.report))
