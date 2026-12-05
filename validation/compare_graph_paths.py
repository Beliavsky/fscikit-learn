"""Exact sklearn 1.6.1 BFS mappings versus one-based native length vectors."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.utils.graph import single_source_shortest_path_length


def fixtures():
    for n,density,cutoff,mode in itertools.product([1,2,7,31],[0.,.15,.7,1.],[None,0,1,3],range(4)):
        rng=np.random.RandomState(311+n+int(density*100))
        graph=(rng.uniform(size=(n,n))<density).astype(float)
        graph*=rng.choice([-3.,1.,2.],size=(n,n))
        if mode==0 and n>2:
            graph[0,1]=np.nan;graph[1,2]=np.inf
        yield graph,mode,n//2,cutoff,False,'random'
    for n,p,source,cutoff in itertools.product([1,3,5],[0,2,7],[0,2],[None,0,1,2]):
        graph=np.zeros((n,p));graph[:,0:min(p,3)]=1
        for mode in [0,3]:yield graph,mode,source,cutoff,False,'rectangular'
    for cutoff in [None,0,1,7]:
        graph=np.zeros((7,7));graph[0,1]=1;graph[1,2]=-1;graph[2,0]=1;graph[2,3]=2
        yield graph,3,0,cutoff,True,'raw stored-zero duplicates'
    for n,source,cutoff in [(0,0,None),(4,-1,None),(4,4,None),(4,0,-2)]:
        for mode in [0,1,2,3]:yield np.zeros((n,n)),mode,source,cutoff,False,'invalid'


def run(executable,report):
    import sklearn,scipy,sklearn.utils.graph as source
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__).resolve(),Path(source.__file__)]}
    records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-graph-inputs-') as directory:
        inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
        for number,(dense,mode,start,cutoff,raw,kind) in enumerate(fixtures()):
            n,p=dense.shape
            if mode==3:
                if raw:
                    # Every dense cell has stored +1/-1 cancellations: the
                    # resulting numeric zeros still represent structural edges.
                    indptr=np.arange(0,2*n*p+1,2*p,dtype=int)
                    indices=np.tile(np.repeat(np.arange(p),2),n)
                    data=np.tile([1.,-1.],n*p)
                    operand=csr_matrix((data,indices,indptr),shape=(n,p))
                else:operand=csr_matrix(dense)
                rows=[f'{n} {p} {mode} {start+1} {-1 if cutoff is None else cutoff}',str(operand.nnz),
                    ' '.join(map(str,operand.indptr+1))]
                if operand.nnz:rows+=[' '.join(map(str,operand.indices+1)),' '.join(map(str,operand.data))]
            else:
                operand=dense if mode==0 else (dense!=0) if mode==2 else dense.astype(int)
                rows=[f'{n} {p} {mode} {start+1} {-1 if cutoff is None else cutoff}']
                rows+=[' '.join(map(str,row if mode==0 else row.astype(int))) for row in operand] if p else []
            inp.write_text('\n'.join(rows)+'\n')
            error=None;expected=None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    mapping=single_source_shortest_path_length(operand,start,cutoff=cutoff)
                    expected=np.full(n,-1,dtype=int)
                    for node,length in mapping.items():expected[node]=length
                except (ValueError,IndexError) as problem:error=type(problem).__name__+': '+str(problem)
            native=subprocess.run([str(executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[]
            if bool(native.returncode)!=bool(error):differences.append('rejection')
            if error is None and native.returncode==0:
                values=np.fromstring(out.read_text(),sep=' ',dtype=int)
                if not np.array_equal(values,np.r_[n,expected]):differences.append('length vector')
            records.append(dict(case=number,shape=[n,p],mode=mode,source=start,cutoff=cutoff,kind=kind,
                expected=None if expected is None else expected.tolist(),source_error=error,
                source_warnings=[str(t.message) for t in caught],native_returncode=native.returncode,
                differences=differences,stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']]
    result=dict(configurations=len(records),failures=failures,paired_rejections=sum(bool(t['source_error']) and t['native_returncode']!=0 for t in records),
        versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__),records=records,inputs_sha256=frozen)
    report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(result,indent=2)+'\n')
    print('Graph shortest paths:',len(records),'cases; strict differences:',failures,flush=True)
    return not failures


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();raise SystemExit(not run(a.executable.resolve(),a.report))
